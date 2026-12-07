
"""
Uber Ride Analysis Project
--------------------------
Data cleaning, EDA, visualization and hourly ride-demand forecasting.

Run:
    python main.py

Input:
    data/uber.csv

Output:
    outputs/
"""

from pathlib import Path
import logging
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
import joblib

warnings.filterwarnings("ignore")

# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"
CHART_DIR = OUTPUT_DIR / "charts"
REPORT_DIR = OUTPUT_DIR / "reports"
MODEL_DIR = OUTPUT_DIR / "models"

DATA_FILE = DATA_DIR / "uber.csv"

RANDOM_STATE = 42

for folder in [OUTPUT_DIR, CHART_DIR, REPORT_DIR, MODEL_DIR]:
    folder.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. LOGGING CONFIGURATION
# --------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(
            OUTPUT_DIR / "project.log",
            encoding="utf-8"
        ),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)


# --------------------------------------------------
# 3. DATASET LOADING
# --------------------------------------------------

def load_dataset():

    logger.info("Loading Uber dataset...")

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_FILE}\n"
            "Please place uber.csv inside the data folder."
        )

    df = pd.read_csv(DATA_FILE, low_memory=False)

    if df.empty:
        raise ValueError("The uploaded dataset is empty.")

    df.columns = (
        df.columns
        .str.strip()
        .str.lower()
        .str.replace(" ", "_")
    )

    logger.info(f"Dataset loaded successfully: {df.shape}")

    return df


# --------------------------------------------------
# 4. COLUMN IDENTIFICATION
# --------------------------------------------------

def identify_column(df, candidates):

    for column in candidates:
        if column in df.columns:
            return column

    return None


# --------------------------------------------------
# 5. DATA CLEANING AND PREPROCESSING
# --------------------------------------------------

def preprocess_data(df):

    logger.info("Starting data preprocessing...")

    original_count = len(df)

    # Identify datetime column
    datetime_column = identify_column(
        df,
        [
            "pickup_datetime",
            "date_time",
            "datetime",
            "timestamp",
            "date",
            "pickup_date",
            "tpep_pickup_datetime"
        ]
    )

    if datetime_column is None:
        raise ValueError(
            "No pickup datetime column found. "
            "Please check your dataset columns."
        )

    # Standardize datetime column
    df["pickup_datetime"] = pd.to_datetime(
        df[datetime_column],
        errors="coerce",
        utc=True
    )

    # Convert to timezone-naive timestamps.
    # Use the source dataset's documented timezone.
    df["pickup_datetime"] = (
        df["pickup_datetime"].dt.tz_convert(None)
    )

    # Remove records with invalid timestamps
    df = df.dropna(subset=["pickup_datetime"]).copy()

    # Remove duplicate records
    df = df.drop_duplicates().copy()

    # Identify optional numeric columns
    latitude_column = identify_column(
        df,
        ["pickup_latitude", "start_lat", "latitude"]
    )

    longitude_column = identify_column(
        df,
        ["pickup_longitude", "start_lon", "longitude"]
    )

    fare_column = identify_column(
        df,
        ["fare_amount", "fare", "total_amount"]
    )

    passenger_column = identify_column(
        df,
        ["passenger_count", "passengers"]
    )

    # Standardize coordinate names
    if latitude_column:
        df["pickup_latitude"] = pd.to_numeric(
            df[latitude_column],
            errors="coerce"
        )

        df.loc[
            ~df["pickup_latitude"].between(-90, 90),
            "pickup_latitude"
        ] = np.nan

    if longitude_column:
        df["pickup_longitude"] = pd.to_numeric(
            df[longitude_column],
            errors="coerce"
        )

        df.loc[
            ~df["pickup_longitude"].between(-180, 180),
            "pickup_longitude"
        ] = np.nan

    # Standardize fare column
    if fare_column:
        df["fare_amount"] = pd.to_numeric(
            df[fare_column],
            errors="coerce"
        )

        df.loc[
            df["fare_amount"] <= 0,
            "fare_amount"
        ] = np.nan

    # Standardize passenger column
    if passenger_column:
        df["passenger_count"] = pd.to_numeric(
            df[passenger_column],
            errors="coerce"
        )

        df.loc[
            df["passenger_count"] <= 0,
            "passenger_count"
        ] = np.nan

    # Feature engineering
    df["year"] = df["pickup_datetime"].dt.year
    df["month"] = df["pickup_datetime"].dt.month
    df["day"] = df["pickup_datetime"].dt.day
    df["hour"] = df["pickup_datetime"].dt.hour

    df["day_of_week"] = (
        df["pickup_datetime"].dt.dayofweek
    )

    df["day_name"] = (
        df["pickup_datetime"].dt.day_name()
    )

    df["is_weekend"] = (
        df["day_of_week"] >= 5
    ).astype(int)

    df["date"] = (
        df["pickup_datetime"].dt.date
    )

    df = df.sort_values("pickup_datetime").reset_index(
        drop=True
    )

    logger.info(
        f"Original records: {original_count}"
    )

    logger.info(
        f"Cleaned records: {len(df)}"
    )

    logger.info(
        f"Removed records: {original_count - len(df)}"
    )

    logger.info("Preprocessing completed.")

    return df


# --------------------------------------------------
# 6. SAVE CLEANED DATA
# --------------------------------------------------

def save_cleaned_data(df):

    output_file = OUTPUT_DIR / "cleaned_data.csv"

    df.to_csv(output_file, index=False)

    logger.info(f"Cleaned dataset saved: {output_file}")


# --------------------------------------------------
# 7. EXPLORATORY DATA ANALYSIS
# --------------------------------------------------

def perform_eda(df):

    logger.info("Starting exploratory data analysis...")

    total_rides = len(df)

    # Summary statistics
    summary = {
        "total_rides": int(total_rides),
        "start_date": str(df["pickup_datetime"].min()),
        "end_date": str(df["pickup_datetime"].max()),
        "unique_days": int(df["date"].nunique()),
        "average_rides_per_record": 1
    }

    # Hourly demand
    hourly_rides = df.groupby("hour").size()

    # Weekday demand
    weekday_rides = (
        df.groupby("day_name")
        .size()
        .reindex([
            "Monday", "Tuesday", "Wednesday",
            "Thursday", "Friday", "Saturday",
            "Sunday"
        ])
    )

    # Monthly demand
    monthly_rides = df.groupby("month").size()

    # Daily demand
    daily_rides = (
        df.groupby("date")
        .size()
    )

    summary["busiest_hour"] = int(
        hourly_rides.idxmax()
    )

    summary["busiest_day"] = str(
        weekday_rides.idxmax()
    )

    summary["busiest_month"] = int(
        monthly_rides.idxmax()
    )

    summary["average_daily_rides"] = float(
        daily_rides.mean()
    )

    summary["average_hourly_rides"] = float(
        hourly_rides.sum() / 24
    )

    # Hourly chart
    plt.figure(figsize=(12, 6))

    sns.barplot(
        x=hourly_rides.index,
        y=hourly_rides.values
    )

    plt.title("Uber Ride Demand by Hour")
    plt.xlabel("Hour of Day")
    plt.ylabel("Number of Rides")

    plt.tight_layout()

    plt.savefig(
        CHART_DIR / "hourly_demand.png",
        dpi=300
    )

    plt.close()

    # Weekday chart
    plt.figure(figsize=(12, 6))

    sns.barplot(
        x=weekday_rides.index,
        y=weekday_rides.values
    )

    plt.title("Uber Rides by Weekday")
    plt.xlabel("Day")
    plt.ylabel("Number of Rides")

    plt.xticks(rotation=30)

    plt.tight_layout()

    plt.savefig(
        CHART_DIR / "weekday_demand.png",
        dpi=300
    )

    plt.close()

    # Monthly chart
    plt.figure(figsize=(10, 6))

    sns.barplot(
        x=monthly_rides.index,
        y=monthly_rides.values
    )

    plt.title("Monthly Uber Ride Demand")
    plt.xlabel("Month")
    plt.ylabel("Number of Rides")

    plt.tight_layout()

    plt.savefig(
        CHART_DIR / "monthly_demand.png",
        dpi=300
    )

    plt.close()

    # Weekday versus hour heatmap
    heatmap_data = df.pivot_table(
        index="day_name",
        columns="hour",
        values="pickup_datetime",
        aggfunc="count",
        fill_value=0
    )

    heatmap_data = heatmap_data.reindex([
        "Monday", "Tuesday", "Wednesday",
        "Thursday", "Friday", "Saturday",
        "Sunday"
    ])

    plt.figure(figsize=(15, 7))

    sns.heatmap(
        heatmap_data,
        cmap="YlOrRd",
        annot=False
    )

    plt.title("Uber Ride Demand: Weekday vs Hour")
    plt.xlabel("Hour")
    plt.ylabel("Weekday")

    plt.tight_layout()

    plt.savefig(
        CHART_DIR / "demand_heatmap.png",
        dpi=300
    )

    plt.close()

    # Daily trend
    plt.figure(figsize=(14, 6))

    daily_rides.plot()

    plt.title("Daily Uber Ride Trend")
    plt.xlabel("Date")
    plt.ylabel("Number of Rides")

    plt.tight_layout()

    plt.savefig(
        CHART_DIR / "daily_trend.png",
        dpi=300
    )

    plt.close()

    # Pickup location visualization
    if {
        "pickup_latitude",
        "pickup_longitude"
    }.issubset(df.columns):

        location_data = df.dropna(
            subset=[
                "pickup_latitude",
                "pickup_longitude"
            ]
        )

        # NYC bounding box for the commonly used
        # New York City dataset.
        # Change this region for other cities.
        nyc_data = location_data[
            location_data["pickup_latitude"].between(
                40.4, 41.0
            )
            &
            location_data["pickup_longitude"].between(
                -74.3, -73.6
            )
        ]

        if not nyc_data.empty:

            plt.figure(figsize=(10, 8))

            plt.hexbin(
                nyc_data["pickup_longitude"],
                nyc_data["pickup_latitude"],
                gridsize=50,
                cmap="YlOrRd",
                mincnt=1
            )

            plt.colorbar(label="Ride Count")

            plt.title("Uber Pickup Location Density")
            plt.xlabel("Longitude")
            plt.ylabel("Latitude")

            plt.tight_layout()

            plt.savefig(
                CHART_DIR / "pickup_location_density.png",
                dpi=300
            )

            plt.close()

    # Fare analysis
    if (
        "fare_amount" in df.columns
        and df["fare_amount"].notna().any()
    ):

        fare_data = df.dropna(
            subset=["fare_amount"]
        )

        # Exclude extreme values for plotting only.
        upper_limit = fare_data["fare_amount"].quantile(
            0.99
        )

        fare_plot = fare_data[
            fare_data["fare_amount"] <= upper_limit
        ]

        summary["average_fare"] = float(
            fare_data["fare_amount"].mean()
        )

        summary["median_fare"] = float(
            fare_data["fare_amount"].median()
        )

        plt.figure(figsize=(10, 6))

        sns.histplot(
            fare_plot["fare_amount"],
            bins=40,
            kde=True
        )

        plt.title("Uber Fare Distribution")
        plt.xlabel("Fare Amount")
        plt.ylabel("Frequency")

        plt.tight_layout()

        plt.savefig(
            CHART_DIR / "fare_distribution.png",
            dpi=300
        )

        plt.close()

        # Average fare by hour
        average_fare = (
            fare_data.groupby("hour")["fare_amount"]
            .mean()
        )

        plt.figure(figsize=(12, 6))

        average_fare.plot(marker="o")

        plt.title("Average Fare by Hour")
        plt.xlabel("Hour")
        plt.ylabel("Average Fare")

        plt.tight_layout()

        plt.savefig(
            CHART_DIR / "average_fare_by_hour.png",
            dpi=300
        )

        plt.close()

    else:

        logger.warning(
            "Fare analysis skipped: fare_amount "
            "is not available in this dataset."
        )

    # Save statistics
    with open(
        REPORT_DIR / "summary_statistics.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    logger.info("EDA completed.")

    return summary


# --------------------------------------------------
# 8. HOURLY DEMAND FORECASTING
# --------------------------------------------------

def forecast_ride_demand(df):

    logger.info("Starting demand forecasting...")

    # Aggregate individual rides into hourly counts
    hourly_data = (
        df.set_index("pickup_datetime")
        .resample("h")
        .size()
        .rename("ride_count")
        .to_frame()
    )

    if len(hourly_data) < 200:
        logger.warning(
            "Not enough hourly observations for "
            "a reliable forecasting model. "
            "At least 200 hours are required."
        )
        return None

    # Fill missing hours with zero only if the
    # observation period is known to be complete.
    hourly_data = hourly_data.asfreq("h", fill_value=0)

    # Time-based features
    hourly_data["hour"] = (
        hourly_data.index.hour
    )

    hourly_data["day_of_week"] = (
        hourly_data.index.dayofweek
    )

    hourly_data["month"] = (
        hourly_data.index.month
    )

    hourly_data["is_weekend"] = (
        hourly_data["day_of_week"] >= 5
    ).astype(int)

    # Historical demand features
    hourly_data["lag_1"] = (
        hourly_data["ride_count"].shift(1)
    )

    hourly_data["lag_24"] = (
        hourly_data["ride_count"].shift(24)
    )

    hourly_data["lag_168"] = (
        hourly_data["ride_count"].shift(168)
    )

    hourly_data["rolling_mean_24"] = (
        hourly_data["ride_count"]
        .shift(1)
        .rolling(24)
        .mean()
    )

    hourly_data = hourly_data.dropna()

    feature_columns = [
        "hour",
        "day_of_week",
        "month",
        "is_weekend",
        "lag_1",
        "lag_24",
        "lag_168",
        "rolling_mean_24"
    ]

    X = hourly_data[feature_columns]
    y = hourly_data["ride_count"]

    # Chronological 80:20 split.
    # Do not randomly shuffle time-series data.
    split_index = int(len(hourly_data) * 0.8)

    X_train = X.iloc[:split_index]
    X_test = X.iloc[split_index:]

    y_train = y.iloc[:split_index]
    y_test = y.iloc[split_index:]

    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=2,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    # Evaluation
    mae = mean_absolute_error(
        y_test,
        predictions
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_test,
            predictions
        )
    )

    r2 = r2_score(
        y_test,
        predictions
    )

    metrics = {
        "MAE": float(mae),
        "RMSE": float(rmse),
        "R2": float(r2)
    }

    logger.info(f"Model metrics: {metrics}")

    # Save model and metadata
    joblib.dump(
        {
            "model": model,
            "features": feature_columns
        },
        MODEL_DIR / "ride_demand_model.joblib"
    )

    # Actual vs predicted graph
    plt.figure(figsize=(14, 6))

    plt.plot(
        y_test.index,
        y_test.values,
        label="Actual Demand"
    )

    plt.plot(
        y_test.index,
        predictions,
        label="Predicted Demand"
    )

    plt.title("Actual vs Predicted Uber Ride Demand")
    plt.xlabel("Date")
    plt.ylabel("Ride Count")

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        CHART_DIR / "actual_vs_predicted.png",
        dpi=300
    )

    plt.close()

    # Save evaluation metrics
    with open(
        REPORT_DIR / "model_metrics.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4
        )

    # Feature importance
    importance = pd.Series(
        model.feature_importances_,
        index=feature_columns
    ).sort_values(ascending=False)

    plt.figure(figsize=(10, 6))

    importance.plot(kind="bar")

    plt.title("Ride Demand Model Feature Importance")
    plt.xlabel("Features")
    plt.ylabel("Importance")

    plt.tight_layout()

    plt.savefig(
        CHART_DIR / "feature_importance.png",
        dpi=300
    )

    plt.close()

    logger.info("Forecasting completed.")

    return metrics


# --------------------------------------------------
# 9. GENERATE PROJECT REPORT
# --------------------------------------------------

def generate_report(summary, metrics):

    logger.info("Generating final project report...")

    report_file = REPORT_DIR / "project_report.txt"

    with open(
        report_file,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "UBER RIDE ANALYSIS PROJECT\n"
        )

        file.write("=" * 50 + "\n\n")

        file.write("DATASET SUMMARY\n")
        file.write("-" * 30 + "\n")

        for key, value in summary.items():

            file.write(
                f"{key}: {value}\n"
            )

        file.write("\nMACHINE LEARNING RESULTS\n")
        file.write("-" * 30 + "\n")

        if metrics:

            for key, value in metrics.items():

                file.write(
                    f"{key}: {value:.4f}\n"
                )

        else:

            file.write(
                "Forecasting was not performed.\n"
            )

        file.write(
            "\nNote: Results are calculated from "
            "the supplied dataset.\n"
        )

    logger.info(
        f"Project report saved: {report_file}"
    )


# --------------------------------------------------
# 10. MAIN EXECUTION
# --------------------------------------------------

def main():

    try:

        logger.info(
            "========== UBER ANALYSIS STARTED =========="
        )

        # Load
        df = load_dataset()

        # Clean
        cleaned_df = preprocess_data(df)

        # Save
        save_cleaned_data(cleaned_df)

        # EDA
        summary = perform_eda(cleaned_df)

        # ML
        metrics = forecast_ride_demand(cleaned_df)

        # Report
        generate_report(summary, metrics)

        logger.info(
            "========== PROJECT COMPLETED SUCCESSFULLY =========="
        )

        print("\nPROJECT EXECUTION COMPLETED!")

        print("\nSUMMARY:")

        print(
            json.dumps(
                summary,
                indent=4
            )
        )

        if metrics:
            print("\nMODEL METRICS:")
            print(json.dumps(metrics, indent=4))

        print(
            f"\nCheck generated files inside: {OUTPUT_DIR}"
        )

    except Exception as error:

        logger.exception(
            f"Project execution failed: {error}"
        )

        raise


if __name__ == "__main__":
    main()
