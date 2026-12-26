
"""
ChurnShield - Feature Engineering Module

Creates additional customer features for churn prediction
and retention campaign analysis.
"""

import pandas as pd
import numpy as np


def create_features(data):
    """
    Prepare customer data and generate useful features.
    """

    data = data.copy()

    # Convert numerical columns
    data["tenure"] = pd.to_numeric(
        data["tenure"], errors="coerce"
    )

    data["MonthlyCharges"] = pd.to_numeric(
        data["MonthlyCharges"], errors="coerce"
    )

    data["TotalCharges"] = pd.to_numeric(
        data["TotalCharges"], errors="coerce"
    )

    # Replace infinite values
    data.replace([np.inf, -np.inf], np.nan, inplace=True)

    # Create tenure groups
    data["tenure_group"] = pd.cut(
        data["tenure"],
        bins=[-1, 12, 24, 48, 60, float("inf")],
        labels=[
            "0-12 months",
            "13-24 months",
            "25-48 months",
            "49-60 months",
            "Above 60 months"
        ]
    )

    # Calculate number of subscribed services
    service_columns = [
        "PhoneService",
        "MultipleLines",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies"
    ]

    available_services = [
        col for col in service_columns if col in data.columns
    ]

    data["TotalServices"] = (
        data[available_services]
        .eq("Yes")
        .sum(axis=1)
    )

    # Create average monthly spending feature
    data["AverageMonthlySpending"] = (
        data["TotalCharges"] /
        data["tenure"].replace(0, np.nan)
    )

    # Fill missing numerical values
    data["AverageMonthlySpending"] = (
        data["AverageMonthlySpending"].fillna(
            data["MonthlyCharges"]
        )
    )

    return data
